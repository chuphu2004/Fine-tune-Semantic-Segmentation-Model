"""B02: NightCity (Tan et al., TIP 2021) night driving images -> BDD100K 19-class format.
Labels: Cityscapes labelIds -> trainIds (official table, common.CS_LABELID_TO_TRAINID). Selection: images that contain
minority classes, ranked by target_score, near-duplicate frames removed (pHash), at most 20% from one city."""
import os, sys, glob, json, argparse
import numpy as np, pandas as pd, imagehash
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
from common import *

RAW = os.path.join(ROOT, 'external_raw/nightcity')
MIN_PX = 150          # min pixels of a class at native 1024x512 to count as present (~280 px at 1280x720)
MAX_IGNORE = 0.35     # reject masks with more than 35% unlabeled pixels
DUP_HAM = 10          # pHash Hamming distance <= this -> near-duplicate frame
# Self-review 2026-12-09 (qc_self/SELF_QC_REPORT.md, SELF-01): in NightCity NYC/Dubai sequences the ego-vehicle hood is visible and is
# often labelled road (21/25 inspected frames) or even person/rider, instead of ignore as in BDD/Cityscapes. Keep frames of those
# cameras only when the bottom 10% rows are mostly ignore (hood correctly excluded).
HOOD_CITIES = {'nyc', 'dubai'}; MIN_BOTTOM_IGNORE = 0.5

def scan(args):
    split, lab = args
    name = os.path.basename(lab).replace('_labelIds.png', '')
    img_p = os.path.join(RAW, 'NightCity-images/images', split, name + '.png')
    if not os.path.exists(img_p): return None
    m = labelid_to_trainid(np.array(Image.open(lab)))
    h = class_hist(m); n = m.size
    score, present = target_score(h, MIN_PX, night=True)
    img = imread(img_p)
    lum, _ = luminance_stats(img)
    bottom_ign = float((m[-m.shape[0] // 10:] == IGNORE).mean())
    return dict(split=split, name=name, bottom_ign=bottom_ign, img=img_p, lab=lab, city=name.rsplit('_', 1)[0].lower(), score=score, present='|'.join(present),
                ignore=h[255] / n, lum=lum, gray=is_grayscale(img), sharp=sharpness(img), phash=str(imagehash.phash(Image.open(img_p).convert('RGB'))))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=260); ap.add_argument('--batch', default='B02'); a = ap.parse_args()
    jobs = [(s, f) for s in ['train', 'val'] for f in sorted(glob.glob(os.path.join(RAW, 'NightCity-label/label', s, '*_labelIds.png')))]
    with ProcessPoolExecutor(8) as ex: rows = [r for r in ex.map(scan, jobs, chunksize=32) if r]
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, 'progress/thu/domain_adaptation/qc_self', a.batch), exist_ok=True)
    df.to_csv(os.path.join(ROOT, 'progress/thu/domain_adaptation/qc_self', a.batch, 'candidates_all.csv'), index=False)
    log = {'scanned': len(df)}
    df = df[df.present != '']; log['has_target_class'] = len(df)
    df = df[df.ignore <= MAX_IGNORE]; log['ignore<=0.35'] = len(df)
    df = df[~df.gray & (df.lum >= 8)]; log['color_and_not_black'] = len(df)
    df = df[~(df.city.isin(HOOD_CITIES) & (df.bottom_ign < MIN_BOTTOM_IGNORE))]; log['hood_ok'] = len(df)
    df = df.sort_values('score', ascending=False)
    cap = int(0.2 * a.n); sel, hashes, per_city, dup = [], [], {}, 0
    for r in df.itertuples():
        hh = imagehash.hex_to_hash(r.phash)
        if any(hh - x <= DUP_HAM for x in hashes): dup += 1; continue
        if per_city.get(r.city, 0) >= cap: continue
        sel.append(r); hashes.append(hh); per_city[r.city] = per_city.get(r.city, 0) + 1
        if len(sel) >= a.n: break
    log.update(near_dup_skipped=dup, selected=len(sel), per_city=per_city)
    meta = []
    for i, r in enumerate(sel):
        img = imread(r.img); m = labelid_to_trainid(np.array(Image.open(r.lab)))
        img2, m2, info = normalize_pair(img, m)
        if img2 is None: continue
        stage(a.batch, f'nc_{r.split}_{r.name}', img2, m2, meta, dict(
            source_dataset='NightCity', source_id=f'NightCity/{r.split}/{r.name}', src_img=os.path.relpath(r.img, ROOT), src_lab=os.path.relpath(r.lab, ROOT),
            timeofday='night', city=r.city, present=r.present, score=round(r.score, 3), orig_w=info['orig_w'], orig_h=info['orig_h'],
            crop='x%d_y%d_w%d_h%d' % info['crop'], scale=info['scale'], target_px_kept=round(info['target_px_kept'], 3), lum=round(r.lum, 1)))
    pd.DataFrame(meta).to_csv(os.path.join(STAGE, a.batch, 'meta.csv'), index=False)
    json.dump(log, open(os.path.join(ROOT, 'progress/thu/domain_adaptation/qc_self', a.batch, 'selection_log.json'), 'w'), indent=1)
    print(json.dumps(log, indent=1))
