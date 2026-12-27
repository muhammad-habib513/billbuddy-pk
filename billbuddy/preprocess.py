import cv2, numpy as np

def load_image(src, name=""):
    """Path or bytes (image or PDF first page) -> BGR ndarray."""
    if isinstance(src, (bytes, bytearray)):
        data = bytes(src)
        if name.lower().endswith(".pdf") or data[:4] == b"%PDF":
            import fitz
            pix = fitz.open(stream=data, filetype="pdf")[0].get_pixmap(dpi=200)
            arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR if pix.n == 3 else cv2.COLOR_RGBA2BGR)
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if str(src).lower().endswith(".pdf"):
        return load_image(open(src, "rb").read(), ".pdf")
    return cv2.imread(str(src))

def resize(img, max_side=2000):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC) if s != 1 else img

def deskew(img, max_angle=15):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    pts = np.column_stack(np.where(th > 0))
    if len(pts) < 200: return img
    angle = cv2.minAreaRect(pts[:, ::-1].astype(np.float32))[-1]
    if angle > 45: angle -= 90
    elif angle < -45: angle += 90
    if abs(angle) < 0.5 or abs(angle) > max_angle: return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def enhance(img):
    """Denoise + local contrast (CLAHE on luminance). Keeps 3 channels for PaddleOCR."""
    img = cv2.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

def preprocess(img, do_deskew=True, do_enhance=True):
    img = resize(img)
    if do_deskew: img = deskew(img)
    if do_enhance: img = enhance(img)
    return img
