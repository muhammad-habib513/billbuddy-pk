# Data (not included)

The evaluation used 29 photographs of LESCO electricity bills. They contain names, addresses and
reference numbers, so **the images and the real `labels.json` are not in this repository** (see `.gitignore`).

To reproduce the evaluation with your own bills:

```
data/
  images/bill01.jpg ...        one bill per image (or run: python split_pdf.py my_bills.pdf)
  labels.json                  ground truth, same format as labels.example.json
  meta.json                    {"bill01.jpg": {"split": "dev"|"test", "group": "<layout name>"}}
```

* `labels.example.json` shows the format with made-up values. Leave out a field that is not on a bill
  (for example units on three-phase bills, which print separate peak and off-peak units).
* `amount_after_due_date` is the first figure, the one labelled "Upto <date>".
* `meta.json` in this repo is the real dev/test split used for the reported results
  (6 dev bills for tuning, 23 held-out test bills).
