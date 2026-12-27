"""Evaluate extraction methods on the hand-labelled set.
data/images/<name>.jpg + data/labels.json (+ optional data/meta.json with split/group per image)
Usage: python evaluate.py --methods rules ocr_llm vlm [--split test|dev|all] [--no-preprocess]
"""
import argparse, json, pathlib
import pandas as pd
from billbuddy.schema import FIELDS, normalize
from billbuddy.preprocess import load_image, preprocess
from billbuddy.ocr import run_ocr, to_text
from billbuddy import pipeline

ap = argparse.ArgumentParser()
ap.add_argument("--methods", nargs="+", default=["rules", "ocr_llm"])
ap.add_argument("--no-preprocess", action="store_true")
ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
ap.add_argument("--data", default="data")
a = ap.parse_args()

root = pathlib.Path(a.data)
labels = json.load(open(root / "labels.json", encoding="utf-8"))
mp = root / "meta.json"
meta = json.load(open(mp, encoding="utf-8")) if mp.exists() else {}
if meta and a.split != "all":
    labels = {k: v for k, v in labels.items() if meta.get(k, {}).get("split") == a.split}
print(f"Evaluating {len(labels)} bills (split={a.split})")

rows, errors = [], []
for name, gold in labels.items():
    group = meta.get(name, {}).get("group", "all")
    img = load_image(root / "images" / name)
    tag0 = "_nopre" if a.no_preprocess else ""
    cdir = pathlib.Path("ocr_cache"); cdir.mkdir(exist_ok=True); cf = cdir / f"{name}{tag0}.json"
    if cf.exists(): items = json.load(open(cf))                 # cached OCR (delete ocr_cache/ if OCR engine changes)
    else:
        items = run_ocr(img if a.no_preprocess else preprocess(img)); json.dump(items, open(cf, "w"))
    cache = (items, to_text(items))                             # OCR once, reuse for A and B
    for m in a.methods:
        try:
            res = pipeline.run(img, m, do_preprocess=not a.no_preprocess, ocr_cache=cache)
            pred, sec = res["fields"], res["seconds"]
        except Exception as e:
            pred, sec = {}, 0; print(f"[{m}] {name}: {e}")
        for f in FIELDS:
            if gold.get(f) in (None, ""): continue           # only score fields that are labelled
            ok = normalize(f, pred.get(f)) == normalize(f, gold[f])
            rows.append({"image": name, "group": group, "method": m, "field": f, "correct": int(ok)})
            if not ok: errors.append({"image": name, "group": group, "method": m, "field": f,
                                      "gold": gold[f], "pred": pred.get(f)})
        rows.append({"image": name, "group": group, "method": m, "field": "_latency", "correct": sec})

df = pd.DataFrame(rows)
lat = df[df.field == "_latency"].groupby("method").correct.mean().rename("avg_seconds")
acc = df[df.field != "_latency"]
per_field = acc.pivot_table(index="field", columns="method", values="correct", aggfunc="mean").round(3)
per_group = acc.pivot_table(index="group", columns="method", values="correct", aggfunc="mean").round(3)
overall = acc.groupby("method").correct.mean().rename("overall_field_accuracy").round(3)
doc_level = (acc.groupby(["method", "image"]).correct.min().groupby("method").mean()
             .rename("all_fields_correct_per_bill").round(3))
print("\n== Per-field accuracy ==\n", per_field)
print("\n== Per layout group ==\n", per_group)
print("\n== Summary ==\n", pd.concat([overall, doc_level, lat.round(2)], axis=1))
pathlib.Path("results").mkdir(exist_ok=True)
tag = "_nopre" if a.no_preprocess else ""
per_field.to_csv(f"results/per_field{tag}.csv"); per_group.to_csv(f"results/per_group{tag}.csv")
pd.DataFrame(errors).to_csv(f"results/errors{tag}.csv", index=False)
print(f"\nError list for your error-analysis section -> results/errors{tag}.csv")
