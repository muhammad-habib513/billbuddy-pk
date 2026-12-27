"""OCR every bill once and cache it (ocr_cache/<name>.json + .txt) so you can iterate on rules/prompts
without re-running the slow OCR.  Usage: python dump_ocr.py --data data [--no-preprocess]"""
import argparse, json, pathlib, time
from billbuddy.preprocess import load_image, preprocess
from billbuddy.ocr import run_ocr, to_text

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--no-preprocess", action="store_true")
a = ap.parse_args()
tag = "_nopre" if a.no_preprocess else ""
cdir = pathlib.Path("ocr_cache"); cdir.mkdir(exist_ok=True)
for p in sorted((pathlib.Path(a.data) / "images").glob("*.jpg")):
    cf = cdir / f"{p.name}{tag}.json"
    if cf.exists(): continue
    img = load_image(p); t0 = time.time()
    items = run_ocr(img if a.no_preprocess else preprocess(img))
    json.dump(items, open(cf, "w")); (cdir / f"{p.name}{tag}.txt").write_text(to_text(items), encoding="utf-8")
    print(f"{p.name}: {len(items)} boxes, {time.time()-t0:.1f}s", flush=True)
