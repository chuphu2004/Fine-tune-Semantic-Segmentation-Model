"""Turn QC-passed staged pairs into release candidates (README §0.4):
added_data/<batch>/images/add_<batch>_<nnnn>.jpg + labels/add_<batch>_<nnnn>_train_id.png,
progress/thu/domain_adaptation/data_manifest.csv (one row per image), stats, overlays, AL feature table and list files."""
import os, sys, shutil, argparse, datetime, random
import numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import *

TODAY = datetime.date.today().isoformat()
P = os.path.join(ROOT, 'progress/thu/domain_adaptation')
BDD_PCT = [22.38, 1.98, 13.13, 0.43, 0.72, 0.90, 0.10, 0.39, 12.96, 0.99, 18.13, 0.27, 0.01, 8.06, 1.34, 0.57, 0.02, 0.02, 0.01]  # README §2.2
SRC = {
    'NightCity': dict(author='X. Tan, K. Xu, Y. Cao, Y. Zhang, L. Ma, R. W. H. Lau (NightCity, IEEE TIP 2021); frames from public city-driving videos', license='NightCity terms: non-commercial teaching/research only, cite paper (dmcv.sjtu.edu.cn/people/phd/tanxin/NightCity)',
                      mask='mask có sẵn của dataset nguồn (NightCity labelIds -> Cityscapes trainIds, bảng chính thức)', annot='NightCity annotators'),
    'DarkZurich-val': dict(author='Sakaridis, Dai, Van Gool (ETH Zurich), Dark Zurich ICCV 2019', license='Dark Zurich licence: non-commercial research/teaching, cite paper, NO redistribution (chỉ dùng nội bộ, không public)',
                           mask='mask có sẵn của dataset nguồn (Dark Zurich labelTrainIds, đã đúng 19 class)', annot='Dark Zurich annotators (ETH)'),
    'COCO2017-panoptic': dict(mask='mask có sẵn của dataset nguồn (COCO panoptic) -> ánh xạ label_mapping/coco_panoptic_to_bdd19.csv + luật R1 person->rider', annot='COCO annotators (panoptic 2017)'),
}
TARGET_PRIO = ['rider', 'bicycle', 'train', 'motorcycle', 'traffic light', 'person']

def contact_sheet(items, out, title, cols=4, w=480):
    h = w * 9 // 16; tiles = []
    for img_p, lab_p, cap in items:
        img = imread(img_p); m = np.array(Image.open(lab_p))
        t = np.concatenate([cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), cv2.resize(overlay(img, m, 0.55), (w, h), interpolation=cv2.INTER_AREA)], 0)
        cv2.putText(t, cap, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA); tiles.append(t)
    while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)]
    sheet = np.concatenate(rows, 0)
    leg = np.full((86, sheet.shape[1], 3), 255, np.uint8)
    for i, c in enumerate(CLASS_NAMES):
        x = 8 + (i % 10) * (sheet.shape[1] // 10); y = 8 + (i // 10) * 26
        cv2.rectangle(leg, (x, y), (x + 18, y + 18), tuple(int(v) for v in PALETTE[i][::-1]), -1); cv2.putText(leg, c, (x + 24, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(leg, title, (8, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    imwrite(out, np.concatenate([leg, sheet], 0), [cv2.IMWRITE_JPEG_QUALITY, 88])

from PIL import Image

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--batches', nargs='+', default=['B02', 'B03', 'B04']); a = ap.parse_args()
    manifest, al_rows, stats = [], [], {}
    for b in a.batches:
        st = os.path.join(STAGE, b); meta = pd.read_csv(os.path.join(st, 'meta.csv')); qc = pd.read_csv(os.path.join(P, 'qc_self', b, 'qc_auto.csv'))
        df = meta.merge(qc[['sid', 'pass', 'reasons', 'warn', 'lum', 'sharp', 'ignore_frac', 'targets', 'bdd_min_phash_ham']], on='sid', suffixes=('_src', ''))
        man_p = os.path.join(P, 'qc_self', b, 'manual_review.csv')   # visual self-review: sid,decision(keep/reject/can_review),note
        manual = pd.read_csv(man_p) if os.path.exists(man_p) else pd.DataFrame(columns=['sid', 'decision', 'note'])
        df = df.merge(manual, on='sid', how='left')
        rej = df[(~df['pass']) | (df.decision == 'reject')]
        keep = df[df['pass'] & (df.decision != 'reject')].sort_values('sid').reset_index(drop=True)
        rej[['sid', 'reasons', 'decision', 'note']].to_csv(os.path.join(P, 'qc_self', b, 'rejected.csv'), index=False)
        od = os.path.join(ROOT, 'added_data', b); shutil.rmtree(od, ignore_errors=True)
        os.makedirs(os.path.join(od, 'images')); os.makedirs(os.path.join(od, 'labels'))
        hist = np.zeros(256, np.int64); names = []
        for i, r in keep.iterrows():
            f = f'add_{b}_{i + 1:04d}'; names.append(f)
            shutil.copy2(os.path.join(st, r.sid + '.jpg'), os.path.join(od, 'images', f + '.jpg'))
            shutil.copy2(os.path.join(st, r.sid + '_train_id.png'), os.path.join(od, 'labels', f + '_train_id.png'))
            px = np.array([r[f'px_{k}'] for k in range(19)] + [r.px_255]); hist[:19] += px[:19]; hist[255] += px[19]
            s = SRC[r.source_dataset]; tc = [c for c in TARGET_PRIO if isinstance(r.targets, str) and c in r.targets.split('|')]
            flags = []
            if r.source_dataset == 'COCO2017-panoptic' and r.n_riders > 0: flags.append('rider gán bằng luật R1 (bbox) -> kiểm rider/person')
            if r.source_dataset == 'DarkZurich-val' and r.invalid_frac > 0.2: flags.append(f'{r.invalid_frac:.0%} pixel thuộc vùng invalid (quá tối, nhãn suy từ ảnh ban ngày)')
            if isinstance(r.decision, str) and r.decision == 'can_review': flags.append(str(r.note))
            if isinstance(r.warn, str) and r.warn: flags.append(r.warn)
            if r.source_dataset == 'COCO2017-panoptic':
                author = f'Flickr user {r.flickr_owner} ({r.flickr_page})' if isinstance(r.flickr_owner, str) and r.flickr_owner else f'Flickr author (ảnh gốc {r.flickr_url}; trang Flickr không còn truy xuất được)'
                lic = f'{r.license} ({r.license_url}); annotations COCO CC BY 4.0'; source = f'COCO 2017 {r.source_id.split()[1]} image_id={r.source_id.split("=")[1]} | {r.coco_url}'
            else:
                author, lic, source = s['author'], s['license'], r.source_id
            notes = f'crop {r.crop} từ {r.orig_w}x{r.orig_h} -> resize x{r.scale} ({"INTER_AREA" if r.scale < 1 else "INTER_CUBIC"}; mask NEAREST) -> 1280x720; timeofday={r.timeofday}; staging_id={r.sid}'
            if flags: notes += '; can_review: ' + ' | '.join(flags)
            manifest.append(dict(file=f + '.jpg', batch_id=b, sha256=sha256(os.path.join(od, 'images', f + '.jpg')), target_classes='|'.join(tc), source_type='dataset',
                                 source=source, author=author, license=lic, gen_model='N/A', gen_revision='N/A', gen_method='N/A', prompt='N/A', negative_prompt='N/A', seed='N/A',
                                 steps='N/A', cfg='N/A', gen_params='N/A', mask_method=s['mask'], annotator=s['annot'] + '; chuyển đổi: thu', tool='progress/thu/domain_adaptation/scripts/prepare_*.py',
                                 created_date=TODAY, notes=notes, mask_file=f + '_train_id.png', mask_sha256=sha256(os.path.join(od, 'labels', f + '_train_id.png'))))
            al = dict(image_id=f, batch_id=b, source_dataset=r.source_dataset, timeofday=r.timeofday, mean_luminance=r.lum, sharpness=r.sharp, ignore_frac=r.ignore_frac,
                      n_target_classes=len(tc), target_classes='|'.join(tc), label_origin='dataset_gt', can_review=bool(flags))
            tot = px[:19].sum() + px[19]
            al.update({f'frac_{c.replace(" ", "_")}': round(px[k] / tot, 6) for k, c in enumerate(CLASS_NAMES)})
            al_rows.append(al)
        stats[b] = hist
        with open(os.path.join(od, f'{b}_list.txt'), 'w') as fh: fh.write('\n'.join(names) + '\n')
        # visualisation: 24 random kept pairs (seed 0) + all can_review ones are listed in the manifest
        random.seed(0); smp = random.sample(range(len(keep)), min(24, len(keep)))
        items = [(os.path.join(od, 'images', names[i] + '.jpg'), os.path.join(od, 'labels', names[i] + '_train_id.png'), f'{names[i]} [{keep.timeofday[i]}]') for i in sorted(smp)]
        os.makedirs(os.path.join(P, 'vis'), exist_ok=True)
        contact_sheet(items, os.path.join(P, 'vis', f'{b}_samples.jpg'), f'{b}: 24 random samples (seed 0); top = image, bottom = mask overlay (alpha 0.55, black = 255 ignore)')
        print(b, 'kept', len(keep), 'rejected', len(rej))
    man = pd.DataFrame(manifest); man.to_csv(os.path.join(P, 'data_manifest.csv'), index=False, encoding='utf-8')
    os.makedirs(os.path.join(P, 'al'), exist_ok=True); ald = pd.DataFrame(al_rows); ald.to_csv(os.path.join(P, 'al', 'al_features.csv'), index=False)
    # class pixel statistics per batch vs BDD (README §2.2)
    rows = []
    for k in list(range(19)) + [255]:
        row = dict(id=k, cls=CLASS_NAMES[k] if k < 255 else 'ignore', bdd_pct=BDD_PCT[k] if k < 255 else 17.56)
        for b, hh in stats.items(): row[f'{b}_pct'] = round(100 * hh[k] / hh.sum(), 3); row[f'{b}_px'] = int(hh[k])
        allh = sum(stats.values()); row['all_add_pct'] = round(100 * allh[k] / allh.sum(), 3); row['ratio_vs_bdd'] = round(row['all_add_pct'] / row['bdd_pct'], 2)
        rows.append(row)
    cs = pd.DataFrame(rows); os.makedirs(os.path.join(P, 'stats'), exist_ok=True); cs.to_csv(os.path.join(P, 'stats', 'class_pixel_stats.csv'), index=False)
    # images-per-class table
    fc = [f'frac_{c.replace(" ", "_")}' for c in CLASS_NAMES]
    ipc = (ald[fc] > 0).groupby(ald.batch_id).sum(); ipc.columns = CLASS_NAMES; ipc.loc['all'] = ipc.sum(); ipc.insert(0, 'n_images', list(ald.groupby('batch_id').size()) + [len(ald)])
    ipc.loc[:, 'night_images'] = list(ald[ald.timeofday == 'night'].groupby('batch_id').size().reindex(ipc.index[:-1], fill_value=0)) + [int((ald.timeofday == 'night').sum())]
    ipc.to_csv(os.path.join(P, 'stats', 'images_per_class.csv')); print(ipc.to_string())
    fig, ax = plt.subplots(figsize=(13, 4.5)); x = np.arange(19); wdt = 0.8 / (len(stats) + 1)
    ax.bar(x - 0.4 + wdt / 2, cs.bdd_pct[:19], wdt, label='BDD100K seg (README §2.2)', color='#888888')
    for j, b in enumerate(stats): ax.bar(x - 0.4 + wdt * (j + 1.5), cs[f'{b}_pct'][:19], wdt, label=b)
    ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(CLASS_NAMES, rotation=45, ha='right'); ax.set_ylabel('% pixel (log)'); ax.legend(); ax.set_title('Class pixel share: added batches vs BDD100K')
    plt.tight_layout(); plt.savefig(os.path.join(P, 'vis', 'class_pixel_share.png'), dpi=130)
    print(cs.to_string(index=False))
