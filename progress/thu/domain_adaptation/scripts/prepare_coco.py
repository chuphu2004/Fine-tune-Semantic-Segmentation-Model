"""B03: COCO 2017 panoptic (train+val) street scenes -> BDD100K 19-class format.
Mapping: label_mapping/coco_panoptic_to_bdd19.csv. Rule R1: person riding a bicycle/motorcycle -> rider.
Domain filter: landscape, road+pavement >= 10% of image, >= 60% of pixels mapped to a BDD class, no NoDerivs licence.
Night: >= 1 of 5 captions mentions night/dark/evening AND mean luminance < 80 after download."""
import os, sys, io, re, json, zipfile, argparse, collections
import numpy as np, pandas as pd, requests, imagehash
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
from common import *

RAW = os.path.join(ROOT, 'external_raw/coco')
MAP = pd.read_csv(os.path.join(ROOT, 'progress/thu/domain_adaptation/label_mapping/coco_panoptic_to_bdd19.csv'))
CAT2BDD = {int(r.coco_id): int(r.bdd_train_id) for r in MAP.itertuples() if r.coco_id != 0}
ND_LICENSES = {3, 6}            # NoDerivs: cropping/resizing would create a derivative -> excluded
MIN_PX = 100                    # at COCO resolution (~400 px after x2 resize)
NIGHT_RE = re.compile(r'\b(night|nighttime|night-time|dark|darkness|evening|dusk)\b', re.I)
NIGHT_LUM = 80.0

def is_rider(p, v):
    """R1 on bboxes [x,y,w,h]: person p overlaps vehicle v, is horizontally over it, head above it, feet above its ground line."""
    px0, py0, pw, ph = p; vx0, vy0, vw, vh = v
    ix = max(0, min(px0 + pw, vx0 + vw) - max(px0, vx0)); iy = max(0, min(py0 + ph, vy0 + vh) - max(py0, vy0))
    if pw * ph == 0 or ix * iy / (pw * ph) < 0.2: return False
    cx = px0 + pw / 2
    return vx0 <= cx <= vx0 + vw and py0 < vy0 and (py0 + ph) <= vy0 + 0.95 * vh

def seg_classes(segs):
    """Map each segment to a BDD train id, applying R1. Returns {segment_id: train_id}, n_riders."""
    out, n_r = {}, 0
    vehicles = [s for s in segs if s['category_id'] in (2, 4) and not s['iscrowd']]
    for s in segs:
        t = CAT2BDD.get(s['category_id'], IGNORE)
        if s['category_id'] == 1 and not s['iscrowd'] and any(is_rider(s['bbox'], v['bbox']) for v in vehicles): t = CID['rider']; n_r += 1
        out[s['id']] = t
    return out, n_r

def load(split):
    pan = json.load(open(os.path.join(RAW, f'annotations/panoptic_{split}.json'), encoding='utf-8'))
    cap = json.load(open(os.path.join(RAW, f'annotations/captions_{split}.json'), encoding='utf-8'))
    caps = collections.defaultdict(list)
    for c in cap['annotations']: caps[c['image_id']].append(c['caption'])
    imgs = {i['id']: i for i in pan['images']}
    return pan, imgs, caps, {l['id']: l for l in pan['licenses']}

def flickr_author(flickr_url):
    """Owner of a Flickr photo via the public photo.gne redirect (no API key). Returns (owner, page_url) or ('', '')."""
    try:
        pid = os.path.basename(flickr_url).split('_')[0]
        r = requests.get(f'https://www.flickr.com/photo.gne?id={pid}', allow_redirects=True, timeout=20, headers={'User-Agent': 'Mozilla/5.0'})
        m = re.search(r'/photos/([^/]+)/(\d+)', r.url) if r.status_code == 200 else None
        return (m.group(1), 'https://www.flickr.com/photos/%s/%s' % (m.group(1), m.group(2))) if m else ('', '')
    except Exception:
        return '', ''

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=240); ap.add_argument('--batch', default='B03'); a = ap.parse_args()
    qdir = os.path.join(ROOT, 'progress/thu/domain_adaptation/qc_self', a.batch); os.makedirs(qdir, exist_ok=True)
    cands, log = [], collections.Counter()
    for split in ['train2017', 'val2017']:
        pan, imgs, caps, lic = load(split)
        for ann in pan['annotations']:
            info = imgs[ann['image_id']]; w, h = info['width'], info['height']; n = w * h; log['scanned'] += 1
            if info['license'] in ND_LICENSES: log['rej_nd_license'] += 1; continue
            if w < 1280 / 2.25 or w * 720 < h * 1280 * 0.75: log['rej_not_landscape_or_small'] += 1; continue
            cls, n_r = seg_classes(ann['segments_info'])
            area = np.zeros(256, np.int64)
            for s in ann['segments_info']: area[cls[s['id']]] += s['area']
            if (area[CID['road']] + area[CID['sidewalk']]) / n < 0.10: log['rej_not_street'] += 1; continue
            if area[:19].sum() / n < 0.60: log['rej_labeled<60%'] += 1; continue
            night_cap = sum(bool(NIGHT_RE.search(c)) for c in caps[info['id']])
            score, present = target_score(area, MIN_PX, night=night_cap > 0)
            if not present: log['rej_no_target'] += 1; continue
            log['candidate'] += 1
            cands.append(dict(split=split, image_id=info['id'], file_name=info['file_name'], png=ann['file_name'], w=w, h=h, license_id=info['license'],
                              license=lic[info['license']]['name'], license_url=lic[info['license']]['url'], flickr_url=info['flickr_url'], coco_url=info['coco_url'],
                              night_captions=night_cap, n_riders=n_r, present='|'.join(present), score=score, caption=caps[info['id']][0].strip()))
    df = pd.DataFrame(cands).sort_values('score', ascending=False)
    df.to_csv(os.path.join(qdir, 'candidates_all.csv'), index=False)
    # 1) night first (task priority): every candidate with a night caption, best score first (night confirmed later by luminance)
    # 2) then class-balanced round-robin over target classes (rarest first), each time the best remaining image containing that class
    order = ['train', 'rider', 'motorcycle', 'bicycle', 'traffic light', 'person']
    picked = list(df[df.night_captions > 0].itertuples()); ids = {r.image_id for r in picked}
    pools = {c: [r for r in df.itertuples() if c in r.present.split('|')] for c in order}
    n_night_pick = len(picked)
    while len(picked) < n_night_pick + int(a.n * 0.75) and any(pools.values()):
        for c in order:
            while pools[c] and pools[c][0].image_id in ids: pools[c].pop(0)
            if pools[c]: r = pools[c].pop(0); picked.append(r); ids.add(r.image_id)
    print('candidates', len(df), 'picked for download', len(picked), flush=True)
    zips = {s: zipfile.ZipFile(os.path.join(RAW, f'annotations/panoptic_{s}.zip')) for s in ['train2017', 'val2017']}
    segs_by_id = {}
    for split in ['train2017', 'val2017']:
        pan = json.load(open(os.path.join(RAW, f'annotations/panoptic_{split}.json'), encoding='utf-8'))
        for ann in pan['annotations']:
            if ann['image_id'] in ids: segs_by_id[ann['image_id']] = ann['segments_info']
    dl = os.path.join(RAW, 'images'); os.makedirs(dl, exist_ok=True)
    def fetch(r):
        p = os.path.join(dl, r.file_name)
        if not os.path.exists(p):
            b = requests.get(r.coco_url, timeout=60).content
            with open(p, 'wb') as f: f.write(b)
        return p
    with ThreadPoolExecutor(8) as ex: paths = list(ex.map(fetch, picked))
    with ThreadPoolExecutor(4) as ex: authors = list(ex.map(lambda r: flickr_author(r.flickr_url), picked))
    meta, hashes, stats = [], [], collections.Counter()
    for r, p, (owner, page) in zip(picked, paths, authors):
        if r.night_captions > 0 and stats['staged_nightcap'] >= int(0.6 * a.n): stats['skip_nightcap_quota'] += 1; continue
        img = imread(p)
        if img is None: stats['rej_unreadable'] += 1; continue
        if is_grayscale(img): stats['rej_grayscale'] += 1; continue
        pan_png = np.array(Image.open(io.BytesIO(zips[r.split].read(f'panoptic_{r.split}/{r.png}'))).convert('RGB')).astype(np.int64)
        sid_map = pan_png[..., 0] + 256 * pan_png[..., 1] + 65536 * pan_png[..., 2]
        cls, _ = seg_classes(segs_by_id[r.image_id])
        mask = np.full(sid_map.shape, IGNORE, np.uint8)  # id 0 (VOID) and unknown ids stay 255
        for sid, t in cls.items(): mask[sid_map == sid] = t
        if mask.shape != img.shape[:2]: stats['rej_size_mismatch'] += 1; continue
        lum, _ = luminance_stats(img)
        night = r.night_captions > 0 and lum < NIGHT_LUM
        hh = imagehash.phash(Image.open(p).convert('RGB'))
        if any(hh - x <= 8 for x in hashes): stats['rej_near_dup'] += 1; continue
        img2, m2, info = normalize_pair(img, mask)
        if img2 is None: stats['rej_upscale>2.25'] += 1; continue
        _, present = target_score(class_hist(m2), MIN_PX * 4)
        if not present: stats['rej_target_lost_after_crop'] += 1; continue
        hashes.append(hh)
        stage(a.batch, f'coco_{r.image_id:012d}', img2, m2, meta, dict(
            source_dataset='COCO2017-panoptic', source_id=f'COCO {r.split} image_id={r.image_id}', src_img=os.path.relpath(p, ROOT), coco_url=r.coco_url,
            flickr_url=r.flickr_url, flickr_owner=owner, flickr_page=page, license=r.license, license_url=r.license_url,
            timeofday='night' if night else 'day_or_unknown', night_captions=r.night_captions, n_riders=r.n_riders, present='|'.join(present), score=round(r.score, 3),
            caption=r.caption, orig_w=info['orig_w'], orig_h=info['orig_h'], crop='x%d_y%d_w%d_h%d' % info['crop'], scale=info['scale'],
            target_px_kept=round(info['target_px_kept'], 3), lum=round(lum, 1)))
        stats['staged'] += 1; stats['staged_nightcap'] += int(r.night_captions > 0); stats['staged_night_confirmed'] += int(night)
        if stats['staged'] >= a.n: break
    pd.DataFrame(meta).to_csv(os.path.join(STAGE, a.batch, 'meta.csv'), index=False)
    log.update({'post_' + k: v for k, v in stats.items()}); log['picked_for_download'] = len(picked)
    json.dump(dict(log), open(os.path.join(qdir, 'selection_log.json'), 'w'), indent=1)
    print(json.dumps(dict(log), indent=1))
