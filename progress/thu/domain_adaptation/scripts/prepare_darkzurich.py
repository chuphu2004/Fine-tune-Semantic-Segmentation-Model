"""B04: Dark Zurich val (Sakaridis et al., ICCV 2019), 50 night frames with Cityscapes 19-class labelTrainIds -> BDD format.
labelTrainIds already use the same 19 ids as BDD100K (no remapping). 1920x1080 is already 16:9 -> plain resize (no crop).
Frames come from one video sequence -> near-duplicates removed with pHash. 'Invalid' regions (too dark to see, labelled
with the help of daytime reference images) keep their labels; their share is recorded in meta and the file is flagged can_review."""
import os, sys, glob, json, argparse
import numpy as np, pandas as pd, imagehash
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from common import *

RAW = os.path.join(ROOT, 'external_raw/dark_zurich')
MIN_PX = 400
DUP_HAM = 12

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--batch', default='B04'); a = ap.parse_args()
    qdir = os.path.join(ROOT, 'progress/thu/domain_adaptation/qc_self', a.batch); os.makedirs(qdir, exist_ok=True)
    rows = []
    for p in sorted(glob.glob(os.path.join(RAW, 'rgb_anon/val/night/*/*_rgb_anon.png'))):
        name = os.path.basename(p).replace('_rgb_anon.png', ''); seq = os.path.basename(os.path.dirname(p))
        g = os.path.join(RAW, 'gt/val/night', seq, name + '_gt_')
        m = np.array(Image.open(g + 'labelTrainIds.png')); inv = np.array(Image.open(g + 'invIds.png'))
        score, present = target_score(class_hist(m), MIN_PX, night=True)
        rows.append(dict(name=name, seq=seq, img=p, lab=g + 'labelTrainIds.png', score=score, present='|'.join(present), invalid_frac=float(inv.mean()),
                         ignore=float((m == 255).mean()), phash=str(imagehash.phash(Image.open(p).convert('RGB')))))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(qdir, 'candidates_all.csv'), index=False)
    log = {'scanned': len(df)}
    df = df[df.present != '']; log['has_target_class'] = len(df)
    df = df.sort_values('score', ascending=False)
    sel, hashes = [], []
    for r in df.itertuples():
        hh = imagehash.hex_to_hash(r.phash)
        if any(hh - x <= DUP_HAM for x in hashes): continue
        sel.append(r); hashes.append(hh)
    log['after_near_dup_removal'] = len(sel)
    meta = []
    for r in sel:
        img2, m2, info = normalize_pair(imread(r.img), np.array(Image.open(r.lab)))
        stage(a.batch, f'dz_{r.name}', img2, m2, meta, dict(
            source_dataset='DarkZurich-val', source_id=f'Dark Zurich val/night/{r.seq}/{r.name}', src_img=os.path.relpath(r.img, ROOT), src_lab=os.path.relpath(r.lab, ROOT),
            timeofday='night', present=r.present, score=round(r.score, 3), invalid_frac=round(r.invalid_frac, 3), orig_w=info['orig_w'], orig_h=info['orig_h'],
            crop='x%d_y%d_w%d_h%d' % info['crop'], scale=info['scale'], target_px_kept=round(info['target_px_kept'], 3), lum=round(luminance_stats(img2)[0], 1)))
    pd.DataFrame(meta).to_csv(os.path.join(STAGE, a.batch, 'meta.csv'), index=False)
    log['staged'] = len(meta)
    json.dump(log, open(os.path.join(qdir, 'selection_log.json'), 'w'), indent=1); print(log)
