"""Shared constants and helpers for M33 minority-class data addition (owner: thu).
Class order and palette follow README §2.2 (Cityscapes 19 train IDs, 255 = ignore)."""
import hashlib, os
import numpy as np, cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
OUT_W, OUT_H = 1280, 720
IGNORE = 255
CLASS_NAMES = ['road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light', 'traffic sign', 'vegetation', 'terrain', 'sky', 'person', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle']
PALETTE = np.array([[128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156], [190, 153, 153], [153, 153, 153], [250, 170, 30], [220, 220, 0], [107, 142, 35], [152, 251, 152], [70, 130, 180], [220, 20, 60], [255, 0, 0], [0, 0, 142], [0, 0, 70], [0, 60, 100], [0, 80, 100], [0, 0, 230], [119, 11, 32]], np.uint8)
CID = {n: i for i, n in enumerate(CLASS_NAMES)}
# Minority classes (README §0.4); priority 1 then 2. Task scope: train, motorcycle, bicycle, rider, traffic light, person.
TARGET = ['rider', 'bicycle', 'train', 'motorcycle', 'traffic light', 'person']
TARGET_IDS = [CID[c] for c in TARGET]

# Cityscapes labelIds (0..33, -1) -> trainIds, official cityscapesScripts/helpers/labels.py
CS_LABELID_TO_TRAINID = {7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8, 22: 9, 23: 10, 24: 11, 25: 12, 26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18}

def labelid_to_trainid(m):
    lut = np.full(256, IGNORE, np.uint8)
    for k, v in CS_LABELID_TO_TRAINID.items(): lut[k] = v
    return lut[m]

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def best_window(weights_1d, win):
    """Start index of the window of length `win` with max sum of weights; ties -> closest to centre."""
    n = len(weights_1d)
    if win >= n: return 0
    cs = np.concatenate([[0], np.cumsum(weights_1d, dtype=np.float64)])
    s = cs[win:] - cs[:-win]
    best = s.max()
    cand = np.flatnonzero(s >= best - 1e-9)
    centre = (n - win) / 2
    return int(cand[np.argmin(np.abs(cand - centre))])

def normalize_pair(img, mask, max_upscale=2.25):
    """Crop to 16:9 (window maximising target-class pixels, else centred) then resize to 1280x720.
    Image: INTER_AREA when shrinking, INTER_CUBIC when enlarging. Mask: INTER_NEAREST.
    Returns (img, mask, info) or (None, None, info) when the needed upscale is too large."""
    h, w = mask.shape
    tw = np.isin(mask, TARGET_IDS).astype(np.float64)
    if w * OUT_H > h * OUT_W:  # too wide -> crop width
        cw, ch = int(round(h * OUT_W / OUT_H)), h
        x0, y0 = best_window(tw.sum(0), cw), 0
    else:  # too tall -> crop height
        cw, ch = w, int(round(w * OUT_H / OUT_W))
        x0, y0 = 0, best_window(tw.sum(1), ch)
    scale = OUT_W / cw
    info = dict(orig_w=w, orig_h=h, crop=(x0, y0, cw, ch), scale=round(scale, 4), target_px_kept=float(tw[y0:y0 + ch, x0:x0 + cw].sum() / max(tw.sum(), 1)))
    if scale > max_upscale: return None, None, info
    img_c, m_c = img[y0:y0 + ch, x0:x0 + cw], mask[y0:y0 + ch, x0:x0 + cw]
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    img_r = cv2.resize(img_c, (OUT_W, OUT_H), interpolation=interp)
    m_r = cv2.resize(m_c, (OUT_W, OUT_H), interpolation=cv2.INTER_NEAREST)
    return img_r, m_r, info

def class_hist(mask):
    return np.bincount(mask.ravel(), minlength=256)

def colorize(mask):
    out = np.zeros(mask.shape + (3,), np.uint8)
    for i in range(19): out[mask == i] = PALETTE[i]
    return out  # ignore stays black

def overlay(img_bgr, mask, alpha=0.5):
    col = colorize(mask)[..., ::-1]
    o = img_bgr.copy(); valid = mask != IGNORE
    o[valid] = (img_bgr[valid] * (1 - alpha) + col[valid] * alpha).astype(np.uint8)
    return o

def luminance_stats(img_bgr):
    y = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(y.mean()), float(np.percentile(y, 95))

def is_grayscale(img_bgr, tol=4.0):
    b, g, r = [c.astype(np.int16) for c in cv2.split(img_bgr)]
    return float(np.abs(b - g).mean() + np.abs(g - r).mean()) < tol

def sharpness(img_bgr):
    return float(cv2.Laplacian(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())

CLASS_W = {'rider': 3.0, 'bicycle': 3.0, 'train': 3.0, 'motorcycle': 3.0, 'traffic light': 1.5, 'person': 1.0}

def target_score(hist, min_px, night=False):
    """Priority score of a mask: presence (>= min_px) weighted by rarity + bounded amount term + night bonus."""
    s, present = 0.0, []
    for c, w in CLASS_W.items():
        px = hist[CID[c]]
        if px >= min_px:
            present.append(c); s += w + 0.5 * w * min(px / (min_px * 25), 1.0)
    return s + (2.0 if night and present else 0.0), present

STAGE = os.path.join(ROOT, 'added_data', '_staging')

def stage(batch, sid, img, mask, meta_rows, meta):
    """Write a normalised pair into added_data/_staging/<batch>/ (JPEG q95 + PNG mode L) and append meta."""
    d = os.path.join(STAGE, batch); os.makedirs(d, exist_ok=True)
    imwrite(os.path.join(d, sid + '.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    from PIL import Image
    Image.fromarray(np.ascontiguousarray(mask, dtype=np.uint8)).save(os.path.join(d, sid + '_train_id.png'))
    h = class_hist(mask)
    meta.update({'sid': sid, 'batch': batch})
    meta.update({f'px_{i}': int(h[i]) for i in range(19)}); meta['px_255'] = int(h[255])
    meta_rows.append(meta)

def imread(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)

def imwrite(path, img, params=None):
    ext = os.path.splitext(path)[1]
    ok, buf = cv2.imencode(ext, img, params or [])
    assert ok, path
    buf.tofile(path)
