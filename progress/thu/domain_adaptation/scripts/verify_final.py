"""Final machine check on added_data/<batch>/ (README §0.5 step 1, same rules Huong will run): pairs complete, names, 1280x720,
mask mode L with values in 0-18/255, sha256 of image and mask = manifest, required manifest columns filled, no duplicate sha256."""
import os, sys, re, glob
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, sha256
REQ = ['file', 'batch_id', 'sha256', 'target_classes', 'source_type', 'source', 'author', 'license', 'gen_model', 'gen_revision', 'gen_method', 'prompt', 'negative_prompt', 'seed', 'steps', 'cfg', 'gen_params', 'mask_method', 'annotator', 'tool', 'created_date', 'notes']
man = pd.read_csv(os.path.join(ROOT, 'progress/thu/domain_adaptation/data_manifest.csv'), keep_default_na=False, dtype=str).set_index('file'); err = []
err += [f'manifest thiếu cột {c}' for c in REQ if c not in man.reset_index().columns]
err += [f'{f}: cột bắt buộc trống' for f, r in man.iterrows() if (r[[c for c in REQ if c in man.columns]].str.strip() == '').any()]
if man.sha256.duplicated().any(): err.append('sha256 ảnh trùng trong manifest')
n = 0
for b in sorted(set(man.batch_id)):  # only batches of this manifest (B01 copy-paste has its own manifest)
    if not re.fullmatch(r'B\d\d', b): continue
    imgs = sorted(glob.glob(os.path.join(ROOT, 'added_data', b, 'images', '*'))); labs = sorted(glob.glob(os.path.join(ROOT, 'added_data', b, 'labels', '*')))
    if len(imgs) != len(labs): err.append(f'{b}: {len(imgs)} ảnh vs {len(labs)} mask')
    for p in imgs:
        f = os.path.basename(p); n += 1
        if not re.fullmatch(rf'add_{b}_\d{{4}}\.jpg', f): err.append(f'{f}: tên sai')
        lp = os.path.join(ROOT, 'added_data', b, 'labels', f[:-4] + '_train_id.png')
        if not os.path.exists(lp): err.append(f'{f}: thiếu mask'); continue
        im, m = Image.open(p), Image.open(lp)
        if im.size != (1280, 720) or im.mode != 'RGB': err.append(f'{f}: ảnh {im.size} {im.mode}')
        if m.size != (1280, 720) or m.mode != 'L': err.append(f'{f}: mask {m.size} {m.mode}')
        v = np.unique(np.array(m))
        if ((v > 18) & (v != 255)).any(): err.append(f'{f}: giá trị mask ngoài 0-18/255')
        if f not in man.index: err.append(f'{f}: không có trong manifest'); continue
        if man.at[f, 'sha256'] != sha256(p): err.append(f'{f}: sha256 ảnh lệch manifest')
        if man.at[f, 'mask_sha256'] != sha256(lp): err.append(f'{f}: sha256 mask lệch manifest')
if len(man) != n: err.append(f'manifest {len(man)} dòng vs {n} ảnh')
print(f'checked {n} pairs; errors: {len(err)}'); print('\n'.join(err[:50]))
