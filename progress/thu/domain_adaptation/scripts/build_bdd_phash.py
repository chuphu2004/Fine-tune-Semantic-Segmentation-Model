"""Index perceptual hashes (pHash 64-bit + dHash 64-bit) of every BDD100K seg image (train/val/test = 10000).
Used by qc_check.py to prove no added image is a (near-)duplicate of seg/val, minival or test (README §0.4 rule 3).
minival/test are subsets of seg/train + seg/val, so indexing all seg images is a superset check."""
import os, glob, sys
import imagehash, pandas as pd
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT

def h(p):
    im = Image.open(p).convert('RGB')
    return os.path.basename(p), str(imagehash.phash(im)), str(imagehash.dhash(im))

if __name__ == '__main__':
    rows = []
    for split in ['train', 'val', 'test']:
        fs = sorted(glob.glob(os.path.join(ROOT, 'bdd100k_seg/bdd100k/seg/images', split, '*.jpg')))
        with ProcessPoolExecutor(8) as ex:
            for name, ph, dh in ex.map(h, fs, chunksize=64): rows.append((split, name, ph, dh))
        print(split, len(fs), flush=True)
    out = os.path.join(ROOT, 'progress/thu/domain_adaptation/qc_self/bdd_seg_phash.csv')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(rows, columns=['split', 'file', 'phash', 'dhash']).to_csv(out, index=False)
    print('saved', out, len(rows))
