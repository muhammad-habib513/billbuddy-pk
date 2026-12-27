"""Turn your combined PDF of bills into one image per page: data/images/bill01.jpg, bill02.jpg ...
Usage: python split_pdf.py my_bills.pdf [--dpi 200]
If one page holds several bills, crop them apart first (phone gallery / Paint / any PDF-to-JPG splitter),
or use --grid 1x3 (rows x cols) to cut every page into equal tiles."""
import sys, argparse, pathlib, fitz, cv2, numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("pdf"); ap.add_argument("--dpi", type=int, default=200)
ap.add_argument("--grid", default="1x1"); ap.add_argument("--out", default="data/images")
a = ap.parse_args()
rows, cols = map(int, a.grid.lower().split("x"))
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
n = 0
for page in fitz.open(a.pdf):
    pix = page.get_pixmap(dpi=a.dpi)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR if pix.n == 3 else cv2.COLOR_RGBA2BGR)
    h, w = img.shape[:2]
    for r in range(rows):
        for c in range(cols):
            n += 1
            cv2.imwrite(str(out / f"bill{n:02d}.jpg"), img[r*h//rows:(r+1)*h//rows, c*w//cols:(c+1)*w//cols])
print(f"saved {n} images to {out}")
