"""Active-learning helper: rank the added (released) images for the next data version.
Class-aware acquisition (README §0.1 step 4: "class nào còn IoU thấp thì Thư ưu tiên ở lô sau"):
  value(img) = sum_c (1 - IoU_c) * presence_c(img) * w_night  [+ lambda * uncertainty(img) if a per-image uncertainty file is given]
IoU_c comes from a fine-tune run's per-class CSV (results/<run>/per_class_test.csv or per_class_minival.csv: columns class,iou).
Usage: python al_select.py --per-class results/<run>/per_class_minival.csv --k 150 [--uncertainty unc.csv --lam 1.0] [--batches B02 B03]
Output: progress/thu/domain_adaptation/al/al_ranked.csv and al/next_<k>.txt (image ids, one per line)."""
import os, sys, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, CLASS_NAMES

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-class', required=True); ap.add_argument('--k', type=int, default=150); ap.add_argument('--night-weight', type=float, default=1.5)
    ap.add_argument('--min-frac', type=float, default=2e-4, help='pixel fraction for a class to count as present (~184 px at 1280x720)')
    ap.add_argument('--uncertainty', help='CSV image_id,uncertainty (e.g. mean softmax entropy of the current model)'); ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--batches', nargs='*'); a = ap.parse_args()
    P = os.path.join(ROOT, 'progress/thu/domain_adaptation/al'); f = pd.read_csv(os.path.join(P, 'al_features.csv'))
    if a.batches: f = f[f.batch_id.isin(a.batches)]
    pc = pd.read_csv(a.per_class); pc.columns = [c.lower() for c in pc.columns]
    iou = dict(zip(pc['class'], pc['iou'])); miss = [c for c in CLASS_NAMES if c not in iou]
    assert not miss, f'per-class file lacks {miss}'
    gain = np.array([1 - float(iou[c]) if pd.notna(iou[c]) else 1.0 for c in CLASS_NAMES])
    pres = (f[[f'frac_{c.replace(" ", "_")}' for c in CLASS_NAMES]].values >= a.min_frac).astype(float)
    f['value'] = (pres * gain).sum(1) * np.where(f.timeofday == 'night', a.night_weight, 1.0)
    if a.uncertainty:
        u = pd.read_csv(a.uncertainty); f = f.merge(u, on='image_id', how='left')
        un = (f.uncertainty - f.uncertainty.min()) / (f.uncertainty.max() - f.uncertainty.min() + 1e-12)
        f['value'] = f.value / f.value.max() + a.lam * un.fillna(0)
    f = f.sort_values('value', ascending=False)
    f.to_csv(os.path.join(P, 'al_ranked.csv'), index=False)
    with open(os.path.join(P, f'next_{a.k}.txt'), 'w') as fh: fh.write('\n'.join(f.image_id.head(a.k)) + '\n')
    print(f.head(a.k).groupby(['batch_id', 'timeofday']).size().to_string()); print('saved', os.path.join(P, f'next_{a.k}.txt'))
