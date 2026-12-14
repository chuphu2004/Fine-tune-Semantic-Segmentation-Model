"""Self-QC (before hand-off to Huong) of every staged pair in added_data/_staging/<batch>/.
Hard checks = README §0.5 step 1 (format, value range, leakage) + image/label quality rules below.
Writes progress/thu/domain_adaptation/qc_self/<batch>/qc_auto.csv (one row per image, `pass` + `reasons`)."""
import os, sys, glob, argparse
import numpy as np, pandas as pd, imagehash
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from common import *

RULES = dict(leak_ham=10, dup_ham=6, min_lum=8.0, min_p95=40.0, min_sharp=15.0, max_ignore=0.40, min_target_px=300, min_classes=3)

def check(img_p, lab_p, bdd_ph, bdd_dh):
    r, bad = {}, []
    img = imread(img_p)
    if img is None: return dict(reasons='img_unreadable'), None
    r['img_w'], r['img_h'] = img.shape[1], img.shape[0]
    if (r['img_w'], r['img_h']) != (OUT_W, OUT_H): bad.append('img_size')
    im = Image.open(lab_p); r['mask_mode'] = im.mode; m = np.array(im)
    if im.mode != 'L': bad.append('mask_mode')
    if m.shape != (OUT_H, OUT_W): bad.append('mask_size')
    vals = np.unique(m); r['bad_values'] = ' '.join(str(v) for v in vals if not (v <= 18 or v == 255))
    if r['bad_values']: bad.append('mask_values')
    h = class_hist(m); n = m.size
    r['ignore_frac'] = round(h[255] / n, 4); r['n_classes'] = int((h[:19] > 0).sum())
    r['target_px'] = int(h[TARGET_IDS].sum()); r['targets'] = '|'.join(c for c in TARGET if h[CID[c]] >= RULES['min_target_px'])
    if r['ignore_frac'] > RULES['max_ignore']: bad.append('ignore>40%')
    if not r['targets']: bad.append('no_target>=300px')
    if r['n_classes'] < RULES['min_classes']: bad.append('classes<3')
    ys = np.arange(OUT_H)[:, None]
    if h[CID['sky']] > 500 and h[CID['road']] > 500:  # geometry sanity: sky must lie above road (catches flipped / shifted masks)
        r['sky_y'] = float((ys * (m == CID['sky'])).sum() / h[CID['sky']]); r['road_y'] = float((ys * (m == CID['road'])).sum() / h[CID['road']])
        if r['sky_y'] >= r['road_y']: bad.append('sky_below_road')
    warn = []
    bot = m[-OUT_H // 20:]  # bottom 5% rows: ego-vehicle zone in dashcam frames
    for c in TARGET:
        if (bot == CID[c]).any(0).mean() > 0.30: warn.append(f'{c} chiếm >30% bề ngang đáy ảnh (kiểm ego-vehicle/close-up)')
    r['warn'] = ' | '.join(warn)
    r['lum'], r['lum_p95'] = [round(x, 1) for x in luminance_stats(img)]; r['sharp'] = round(sharpness(img), 1); r['gray'] = is_grayscale(img)
    if r['lum'] < RULES['min_lum'] or r['lum_p95'] < RULES['min_p95']: bad.append('too_dark')
    if r['gray']: bad.append('grayscale')
    if r['sharp'] < RULES['min_sharp']: bad.append('blurry')
    pil = Image.open(img_p).convert('RGB'); ph, dh = imagehash.phash(pil), imagehash.dhash(pil)
    dp = np.array([ph - x for x in bdd_ph]); dd = np.array([dh - x for x in bdd_dh]); k = int(dp.argmin())
    r['bdd_min_phash_ham'], r['bdd_min_dhash_ham'], r['bdd_nearest'] = int(dp[k]), int(dd.min()), BDD.iloc[k].split + '/' + BDD.iloc[k].file
    if dp[k] <= RULES['leak_ham'] and dd.min() <= RULES['leak_ham']: bad.append('near_dup_BDD_seg')
    r['phash'] = str(ph); r['reasons'] = ';'.join(bad)
    return r, ph

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--batches', nargs='+', default=['B02', 'B03', 'B04']); a = ap.parse_args()
    BDD = pd.read_csv(os.path.join(ROOT, 'progress/thu/domain_adaptation/qc_self/bdd_seg_phash.csv'))
    bdd_ph = [imagehash.hex_to_hash(x) for x in BDD.phash]; bdd_dh = [imagehash.hex_to_hash(x) for x in BDD.dhash]
    seen = []  # cross-batch duplicate check, in batch order
    for b in a.batches:
        meta = pd.read_csv(os.path.join(STAGE, b, 'meta.csv')); rows = []
        for sid in meta.sid:
            r, ph = check(os.path.join(STAGE, b, sid + '.jpg'), os.path.join(STAGE, b, sid + '_train_id.png'), bdd_ph, bdd_dh)
            if ph is not None:
                near = [s for s, x in seen if ph - x <= RULES['dup_ham']]
                if near: r['reasons'] = ';'.join(filter(None, [r['reasons'], 'dup_of_' + near[0]]))
                else: seen.append((sid, ph))
            r['sid'] = sid; r['pass'] = not r['reasons']; rows.append(r)
        df = pd.DataFrame(rows); out = os.path.join(ROOT, 'progress/thu/domain_adaptation/qc_self', b, 'qc_auto.csv'); df.to_csv(out, index=False)
        print(b, 'checked', len(df), 'pass', int(df['pass'].sum()), '| fail reasons:', df.loc[~df['pass'], 'reasons'].str.split(';').explode().value_counts().to_dict(),
              '| min BDD pHash ham', df.bdd_min_phash_ham.min())
