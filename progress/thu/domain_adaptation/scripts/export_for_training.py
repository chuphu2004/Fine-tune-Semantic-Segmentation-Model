"""Plug RELEASED batches into the training data without touching shared code (pipeline.md §12 rule 1).
BDDSegDataset(split_file, img_dir, mask_dir) reads <img_dir>/<id>.jpg and <mask_dir>/<id>_train_id.png, so the added pairs are
hard-linked (fallback: copied) into the same seg/images/train and seg/labels/train folders (prefix add_ -> no name clash) and a
new split file = base split + the added ids is written. Run only for batches Huong has marked Release (README §0.6).
Usage: python export_for_training.py --batches B02 B03 B04 --base-split <repo>/splits/train.txt --out <repo>/splits/train_data_v1.txt"""
import os, sys, argparse, shutil
sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT

def link(src, dst):
    if os.path.exists(dst): return
    try: os.link(src, dst)
    except OSError: shutil.copy2(src, dst)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--batches', nargs='+', required=True); ap.add_argument('--base-split', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--seg-root', default=os.path.join(ROOT, 'bdd100k_seg/bdd100k/seg')); a = ap.parse_args()
    base = [l.strip() for l in open(a.base_split) if l.strip()]; add = []
    for b in a.batches:
        d = os.path.join(ROOT, 'added_data', b)
        for i in [l.strip() for l in open(os.path.join(d, f'{b}_list.txt')) if l.strip()]:
            link(os.path.join(d, 'images', i + '.jpg'), os.path.join(a.seg_root, 'images/train', i + '.jpg'))
            link(os.path.join(d, 'labels', i + '_train_id.png'), os.path.join(a.seg_root, 'labels/train', i + '_train_id.png')); add.append(i)
    assert not set(base) & set(add)
    with open(a.out, 'w') as fh: fh.write('\n'.join(base + add) + '\n')
    print(f'{len(base)} base + {len(add)} added = {len(base) + len(add)} ids -> {a.out}')
